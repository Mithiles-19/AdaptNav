"""
PyTorch LSTM Trajectory Predictor for AdaptNav.
Processes historical temporal sequences of (x, y, vx, vy) through a stacked LSTM
and predicts multi-step future obstacle positions.
"""

import os
from typing import Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class LSTMTrajectoryNetwork(nn.Module):
    """Deep Recurrent Neural Network for multi-step trajectory extrapolation."""

    def __init__(
        self,
        input_dim: int = 4,      # (x, y, vx, vy)
        hidden_dim: int = 64,
        num_layers: int = 2,
        forecast_steps: int = 5
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.forecast_steps = forecast_steps

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.15 if num_layers > 1 else 0.0
        )
        self.fc_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_steps * 2)  # (x, y) for each future step
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch_size, sequence_length, input_dim)
        Returns: (batch_size, forecast_steps * 2)
        """
        lstm_out, _ = self.lstm(x)
        # Use final time step hidden representation
        last_hidden = lstm_out[:, -1, :]
        out = self.fc_head(last_hidden)
        return out


class LSTMPredictorWrapper:
    """High-level training and inference wrapper for the PyTorch LSTM model."""

    def __init__(self, history_steps: int = 5, forecast_steps: int = 5, device: Optional[str] = None):
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = LSTMTrajectoryNetwork(
            input_dim=4,
            hidden_dim=64,
            num_layers=2,
            forecast_steps=forecast_steps
        ).to(self.device)
        self.is_trained = False

        # Normalization statistics
        self.mean_in: Optional[np.ndarray] = None
        self.std_in: Optional[np.ndarray] = None
        self.mean_out: Optional[np.ndarray] = None
        self.std_out: Optional[np.ndarray] = None

    def fit(self, X_seq: np.ndarray, y: np.ndarray, epochs: int = 15, batch_size: int = 64, lr: float = 0.003):
        """
        Train the LSTM network.
        X_seq shape: (N, history_steps, 4)
        y shape: (N, forecast_steps * 2)
        """
        self.model.train()

        # Compute normalization
        self.mean_in = np.mean(X_seq, axis=(0, 1), keepdims=True)
        self.std_in = np.std(X_seq, axis=(0, 1), keepdims=True) + 1e-6

        self.mean_out = np.mean(y, axis=0, keepdims=True)
        self.std_out = np.std(y, axis=0, keepdims=True) + 1e-6

        X_norm = (X_seq - self.mean_in) / self.std_in
        y_norm = (y - self.mean_out) / self.std_out

        tensor_x = torch.tensor(X_norm, dtype=torch.float32)
        tensor_y = torch.tensor(y_norm, dtype=torch.float32)

        dataset = TensorDataset(tensor_x, tensor_y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                pred = self.model(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch_x.size(0)

        self.is_trained = True
        self.model.eval()

    def predict(self, history_slice: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float]]:
        """
        Predict future [(x1, y1), ..., (xK, yK)] from historical observation sequence.
        """
        if not self.is_trained:
            # Fallback to linear extrapolation if untrained
            cx, cy, cvx, cvy = history_slice[-1]
            return [(cx + cvx * 0.15 * (i + 1), cy + cvy * 0.15 * (i + 1)) for i in range(self.forecast_steps)]

        self.model.eval()
        seq = np.array(history_slice[-self.history_steps:], dtype=np.float32)[np.newaxis, :, :]  # (1, T, 4)
        seq_norm = (seq - self.mean_in) / self.std_in

        with torch.no_grad():
            inp = torch.tensor(seq_norm, dtype=torch.float32).to(self.device)
            out_norm = self.model(inp).cpu().numpy()[0]

        out = out_norm * self.std_out[0] + self.mean_out[0]
        preds = []
        for i in range(self.forecast_steps):
            preds.append((float(out[2 * i]), float(out[2 * i + 1])))
        return preds

    def save(self, filepath: str):
        """Save model weights and normalization constants."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "mean_in": self.mean_in,
            "std_in": self.std_in,
            "mean_out": self.mean_out,
            "std_out": self.std_out,
            "history_steps": self.history_steps,
            "forecast_steps": self.forecast_steps,
            "is_trained": self.is_trained
        }, filepath)

    def load(self, filepath: str) -> bool:
        """Load saved checkpoint."""
        if not os.path.exists(filepath):
            return False
        try:
            ckpt = torch.load(filepath, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            self.mean_in = ckpt["mean_in"]
            self.std_in = ckpt["std_in"]
            self.mean_out = ckpt["mean_out"]
            self.std_out = ckpt["std_out"]
            self.is_trained = ckpt.get("is_trained", True)
            self.model.eval()
            return True
        except Exception as e:
            print(f"Failed to load LSTM weights: {e}")
            return False
