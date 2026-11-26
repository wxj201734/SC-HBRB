import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


EPS = 1e-12


def normalize_belief(values: Sequence[float], n_classes: int) -> List[float]:
    arr = np.asarray(values, dtype=float)
    if arr.size != n_classes:
        out = np.zeros(n_classes, dtype=float)
        out[: min(n_classes, arr.size)] = arr[: min(n_classes, arr.size)]
        arr = out
    total = float(arr.sum())
    if total <= EPS:
        return (np.ones(n_classes) / n_classes).tolist()
    return (arr / total).tolist()


def rule_covers(rule: Dict, df: pd.DataFrame) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for antecedent in rule.get("antecedents", []):
        kind = antecedent.get("kind", "feature")
        if kind == "feature":
            feature = antecedent["feature"]
            if feature not in df.columns:
                return np.zeros(len(df), dtype=bool)
            op = antecedent["op"]
            value = antecedent["value"]
            series = df[feature]
            if op == "<=":
                mask &= (series <= value).to_numpy()
            elif op == ">":
                mask &= (series > value).to_numpy()
            elif op == "==":
                mask &= (series == value).to_numpy()
            elif op == "between":
                low, high = value
                mask &= ((series > low) & (series <= high)).to_numpy()
            else:
                raise ValueError(f"Unsupported antecedent op: {op}")
        elif kind == "view_class":
            col = f"view_pred_{antecedent['view']}"
            if col not in df.columns:
                return np.zeros(len(df), dtype=bool)
            mask &= (df[col] == antecedent["class"]).to_numpy()
        elif kind == "view_belief":
            col = f"view_{antecedent['view']}_belief_{antecedent['class']}"
            if col not in df.columns:
                return np.zeros(len(df), dtype=bool)
            op = antecedent.get("op", ">=")
            value = antecedent["value"]
            if op == ">=":
                mask &= (df[col] >= value).to_numpy()
            elif op == ">":
                mask &= (df[col] > value).to_numpy()
            else:
                raise ValueError(f"Unsupported view belief op: {op}")
        else:
            raise ValueError(f"Unsupported antecedent kind: {kind}")
    return mask


def antecedent_signature(rule: Dict) -> set:
    signature = set()
    for ant in rule.get("antecedents", []):
        if ant.get("kind", "feature") == "feature":
            signature.add((ant.get("feature"), ant.get("op"), str(ant.get("value"))))
        elif ant.get("kind") == "view_class":
            signature.add(("view_class", ant.get("view"), ant.get("class")))
        elif ant.get("kind") == "view_belief":
            signature.add(("view_belief", ant.get("view"), ant.get("class"), ant.get("op")))
    return signature


def jaccard_similarity(left: Dict, right: Dict) -> float:
    a = antecedent_signature(left)
    b = antecedent_signature(right)
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def belief_l1_distance(left: Dict, right: Dict) -> float:
    a = np.asarray(left.get("belief", []), dtype=float)
    b = np.asarray(right.get("belief", []), dtype=float)
    if a.size == 0 or b.size == 0:
        return 0.0
    n = min(a.size, b.size)
    return float(np.abs(a[:n] - b[:n]).sum())


@dataclass
class RuleStatisticsComputer:
    class_labels: Sequence[int]
    target_col: str

    def compute(self, rules: List[Dict], df: pd.DataFrame) -> pd.DataFrame:
        y = df[self.target_col].to_numpy()
        n = len(df)
        class_counts = {int(c): int((y == c).sum()) for c in self.class_labels}
        class_weights = {
            int(c): 1.0 / math.sqrt(max(class_counts[int(c)], 1))
            for c in self.class_labels
        }
        rows = []
        for idx, rule in enumerate(rules):
            mask = rule_covers(rule, df)
            covered_y = y[mask]
            support = int(mask.sum())
            predicted_class = int(rule.get("predicted_class", 0))
            covered_indices = np.flatnonzero(mask)
            correct_mask = covered_y == predicted_class if support else np.array([], dtype=bool)
            correct_indices = covered_indices[correct_mask].tolist()
            correct = len(correct_indices)
            precision = correct / support if support else 0.0
            class_coverage = {
                int(c): int((covered_y == c).sum()) for c in self.class_labels
            }
            weighted_class_coverage = 0.0
            for c in self.class_labels:
                frequency = max(class_counts[int(c)], 1)
                weighted_class_coverage += class_coverage[int(c)] / math.sqrt(frequency)
            class_weighted_correct_coverage = 0.0
            for label in covered_y[correct_mask] if support else []:
                class_weighted_correct_coverage += class_weights[int(label)]
            base_pred = df["base_pred"].to_numpy() if "base_pred" in df.columns else None
            boundary_mask_all = df["is_boundary"].to_numpy(dtype=bool) if "is_boundary" in df.columns else np.zeros(n, dtype=bool)
            if base_pred is not None and support:
                covered_base_pred = base_pred[mask]
                corrected_errors = int(((covered_y == predicted_class) & (covered_base_pred != covered_y)).sum())
                introduced_errors = int(((covered_y != predicted_class) & (covered_base_pred == covered_y)).sum())
            else:
                corrected_errors = 0
                introduced_errors = 0
            net_gain = corrected_errors - introduced_errors
            boundary_mask = mask & boundary_mask_all
            boundary_support = int(boundary_mask.sum())
            if base_pred is not None and boundary_support:
                by = y[boundary_mask]
                bp = base_pred[boundary_mask]
                boundary_gain = int(((by == predicted_class) & (bp != by)).sum())
            else:
                boundary_gain = 0
            class_frequencies = np.asarray([class_counts[int(c)] for c in self.class_labels], dtype=float)
            minority_cutoff = float(np.median(class_frequencies)) if class_frequencies.size else 0.0
            minority_classes = {
                int(c) for c in self.class_labels if class_counts[int(c)] <= minority_cutoff
            }
            minority_gain = corrected_errors if predicted_class in minority_classes else 0
            rows.append(
                {
                    "rule_id": rule.get("id", f"rule_{idx:04d}"),
                    "scope": rule.get("scope", ""),
                    "view": rule.get("view", ""),
                    "residual_type": rule.get("residual_type", "base"),
                    "predicted_class": predicted_class,
                    "support": support,
                    "coverage": support / max(n, 1),
                    "precision": precision,
                    "quality": precision * math.log1p(support),
                    "complexity": len(rule.get("antecedents", [])),
                    "weighted_class_coverage": weighted_class_coverage,
                    "correct_coverage": correct,
                    "class_weighted_correct_coverage": class_weighted_correct_coverage,
                    "corrected_errors": corrected_errors,
                    "introduced_errors": introduced_errors,
                    "net_gain": net_gain,
                    "boundary_support": boundary_support,
                    "boundary_gain": boundary_gain,
                    "minority_gain": minority_gain,
                    "covered_indices": covered_indices.tolist(),
                    "correct_indices": correct_indices,
                    "class_coverage": class_coverage,
                    "class_weights": class_weights,
                }
            )
        return pd.DataFrame(rows)


def compute_rule_statistics(
    rules: List[Dict],
    df: pd.DataFrame,
    target_col: str,
    class_labels: Sequence[int],
) -> pd.DataFrame:
    return RuleStatisticsComputer(class_labels=class_labels, target_col=target_col).compute(
        rules, df
    )


def pairwise_conflict(rule: Dict, selected_rules: Iterable[Dict]) -> float:
    penalty = 0.0
    for other in selected_rules:
        penalty += jaccard_similarity(rule, other) * belief_l1_distance(rule, other)
    return float(penalty)
