"""
neural_vol_model.py
Trains a small neural network to forecast next-day volatility from a
richer feature set than GARCH uses. This is the genuine AI component:
a real supervised learning task (volatility forecasting), trained only
on the training period, evaluated strictly out-of-sample — identical
evaluation protocol to the GARCH benchmark, so the comparison is fair.
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

EPSILON = 1e-8


def train_neural_vol_model(train_features, feature_cols,
                           hidden_layer_sizes=(16, 8), random_state=42):
    X_train = train_features[feature_cols].values
    y_train = np.log(train_features["target_sq_return"].values + EPSILON)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes, activation="relu",
        solver="adam", alpha=0.001, max_iter=2000,
        early_stopping=True, validation_fraction=0.15,
        random_state=random_state
    )
    model.fit(X_train_scaled, y_train)

    train_pred = model.predict(X_train_scaled)
    rmse = np.sqrt(np.mean((train_pred - y_train) ** 2))
    print(f"[NEURAL] MLP trained — architecture {hidden_layer_sizes}")
    print(f"[NEURAL] Training log-variance RMSE: {rmse:.4f}")
    print(f"[NEURAL] Training iterations: {model.n_iter_}")

    return model, scaler


def predict_neural_variance(model, scaler, features, feature_cols) -> pd.Series:
    X_scaled = scaler.transform(features[feature_cols].values)
    log_var_pred = model.predict(X_scaled)
    var_pred = np.exp(log_var_pred)
    return pd.Series(var_pred, index=features.index, name="neural_var")