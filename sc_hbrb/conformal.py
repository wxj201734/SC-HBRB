from typing import List, Sequence

import numpy as np


class ConformalCalibrator:
    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.threshold_: float = 1.0

    def fit(self, beliefs: np.ndarray, true_labels: Sequence[int]) -> "ConformalCalibrator":
        beliefs = np.asarray(beliefs, dtype=float)
        labels = np.asarray(true_labels, dtype=int)
        if len(labels) == 0:
            self.threshold_ = 1.0
            return self
        scores = 1.0 - beliefs[np.arange(len(labels)), labels]
        n = len(scores)
        q_level = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0)
        self.threshold_ = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_sets(self, beliefs: np.ndarray) -> List[List[int]]:
        beliefs = np.asarray(beliefs, dtype=float)
        threshold = self.threshold_
        prediction_sets = []
        for row in beliefs:
            pred_set = np.flatnonzero((1.0 - row) <= threshold).astype(int).tolist()
            if not pred_set:
                pred_set = [int(np.argmax(row))]
            prediction_sets.append(pred_set)
        return prediction_sets
