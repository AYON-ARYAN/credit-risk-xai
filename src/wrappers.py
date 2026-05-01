# src/wrappers.py
import numpy as np

class LGBMWrapper:
    """
    Wrapper around a trained LightGBM booster to provide sklearn-like predict_proba/predict.
    Kept in src.wrappers so it's consistently importable during training and serving.
    """
    def __init__(self, booster):
        self.booster = booster
        try:
            self.best_iteration = booster.best_iteration
        except Exception:
            self.best_iteration = None

    def predict_proba(self, X):
        num_iter = self.best_iteration if self.best_iteration is not None else None
        p = self.booster.predict(X, num_iteration=num_iter)
        return np.vstack([1 - p, p]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
