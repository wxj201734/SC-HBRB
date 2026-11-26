from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .rule_statistics import rule_covers


EPS = 1e-12


class MultiViewHBRBEngine:
    def __init__(
        self,
        feature_groups: Dict[str, List[str]],
        lower_rules: Dict[str, List[Dict]],
        upper_rules: List[Dict],
        class_labels: Sequence[int],
    ):
        self.feature_groups = feature_groups
        self.lower_rules = lower_rules
        self.upper_rules = upper_rules
        self.class_labels = list(class_labels)
        self.n_classes = len(class_labels)

    def _aggregate_rules(self, rules: List[Dict], df: pd.DataFrame) -> np.ndarray:
        beliefs = np.zeros((len(df), self.n_classes), dtype=float)
        weights = np.zeros(len(df), dtype=float)
        for rule in rules:
            mask = rule_covers(rule, df)
            if not mask.any():
                continue
            weight = float(rule.get("weight", 1.0))
            belief = np.asarray(rule.get("belief", np.ones(self.n_classes) / self.n_classes))
            beliefs[mask] += weight * belief
            weights[mask] += weight
        # Performance optimization only: preserve the original rule matching,
        # belief accumulation, and fallback semantics while vectorizing the
        # per-row normalization.
        out = np.empty_like(beliefs)
        fallback = np.ones(self.n_classes, dtype=float) / self.n_classes
        valid = weights > EPS
        row_sums = beliefs.sum(axis=1)
        normalizable = valid & (row_sums > EPS)
        out[normalizable] = beliefs[normalizable] / row_sums[normalizable, None]
        out[~normalizable] = fallback
        return out

    def view_beliefs(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        result = {}
        for view in self.feature_groups:
            result[view] = self._aggregate_rules(self.lower_rules.get(view, []), df)
        return result

    def upper_input_frame(self, view_beliefs: Dict[str, np.ndarray]) -> pd.DataFrame:
        rows = {}
        n = 0
        for view, beliefs in view_beliefs.items():
            n = len(beliefs)
            preds = beliefs.argmax(axis=1)
            rows[f"view_pred_{view}"] = preds
            for cls in range(self.n_classes):
                rows[f"view_{view}_belief_{cls}"] = beliefs[:, cls]
        if not rows:
            return pd.DataFrame(index=range(n))
        return pd.DataFrame(rows)

    def predict_beliefs(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        lower_beliefs = self.view_beliefs(df)
        upper_df = self.upper_input_frame(lower_beliefs)
        final = self._aggregate_rules(self.upper_rules, upper_df)
        return final, lower_beliefs

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        final_beliefs, lower_beliefs = self.predict_beliefs(df)
        pred_indices = final_beliefs.argmax(axis=1)
        predictions = np.asarray([self.class_labels[i] for i in pred_indices], dtype=int)
        return predictions, final_beliefs, lower_beliefs
