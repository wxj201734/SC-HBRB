from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .rule_statistics import normalize_belief, rule_covers


def _class_belief(y: pd.Series, class_labels: Sequence[int]) -> List[float]:
    if len(y) == 0:
        return (np.ones(len(class_labels)) / len(class_labels)).tolist()
    counts = np.asarray([(y == cls).sum() for cls in class_labels], dtype=float)
    counts += 1.0
    return normalize_belief(counts, len(class_labels))


def _majority_class(y: pd.Series, class_labels: Sequence[int]) -> int:
    if len(y) == 0:
        return int(class_labels[0])
    counts = [(int((y == cls).sum()), int(cls)) for cls in class_labels]
    return max(counts)[1]


def generate_feature_rules(
    df: pd.DataFrame,
    features: Sequence[str],
    target_col: str,
    view: str,
    scope: str,
    class_labels: Sequence[int],
) -> List[Dict]:
    rules: List[Dict] = []
    for feature in features:
        series = df[feature]
        unique_values = sorted(series.dropna().unique().tolist())
        conditions = []
        if len(unique_values) <= 6:
            for value in unique_values:
                conditions.append(("==", value, f"{feature} == {value}"))
        else:
            q1, q2 = series.quantile([1 / 3, 2 / 3]).to_numpy()
            if q1 == q2:
                conditions.append(("<=", float(q1), f"{feature} <= {q1:.4f}"))
                conditions.append((">", float(q1), f"{feature} > {q1:.4f}"))
            else:
                conditions.append(("<=", float(q1), f"{feature} <= {q1:.4f}"))
                conditions.append(("between", (float(q1), float(q2)), f"{q1:.4f} < {feature} <= {q2:.4f}"))
                conditions.append((">", float(q2), f"{feature} > {q2:.4f}"))
        for op, value, label in conditions:
            antecedent = {"kind": "feature", "feature": feature, "op": op, "value": value}
            temp_rule = {"antecedents": [antecedent]}
            mask = rule_covers(temp_rule, df)
            covered = df.loc[mask, target_col]
            if len(covered) == 0:
                continue
            predicted = _majority_class(covered, class_labels)
            belief = _class_belief(covered, class_labels)
            rule_id = f"{scope}_{view}_{len(rules):04d}"
            rules.append(
                {
                    "id": rule_id,
                    "scope": scope,
                    "view": view,
                    "description": label,
                    "antecedents": [antecedent],
                    "predicted_class": predicted,
                    "belief": belief,
                    "weight": 1.0,
                }
            )
    return rules


def generate_upper_rules(
    upper_df: pd.DataFrame,
    target: pd.Series,
    views: Sequence[str],
    class_labels: Sequence[int],
) -> List[Dict]:
    work = upper_df.copy()
    work["stress_level"] = target.to_numpy()
    rules: List[Dict] = []
    for view in views:
        for cls in class_labels:
            antecedents = [
                {"kind": "view_class", "view": view, "class": int(cls)},
            ]
            temp_rule = {"antecedents": antecedents}
            mask = rule_covers(temp_rule, work)
            covered = work.loc[mask, "stress_level"]
            if len(covered) > 0:
                rules.append(
                    {
                        "id": f"upper_{view}_pred_{cls}",
                        "scope": "upper",
                        "view": view,
                        "description": f"{view} predicts class {cls}",
                        "antecedents": antecedents,
                        "predicted_class": _majority_class(covered, class_labels),
                        "belief": _class_belief(covered, class_labels),
                        "weight": 1.0,
                    }
                )
            for threshold in (0.40, 0.60):
                antecedents = [
                    {
                        "kind": "view_belief",
                        "view": view,
                        "class": int(cls),
                        "op": ">=",
                        "value": threshold,
                    }
                ]
                temp_rule = {"antecedents": antecedents}
                mask = rule_covers(temp_rule, work)
                covered = work.loc[mask, "stress_level"]
                if len(covered) == 0:
                    continue
                rules.append(
                    {
                        "id": f"upper_{view}_belief_{cls}_{int(threshold * 100)}",
                        "scope": "upper",
                        "view": view,
                        "description": f"{view} belief class {cls} >= {threshold}",
                        "antecedents": antecedents,
                        "predicted_class": _majority_class(covered, class_labels),
                        "belief": _class_belief(covered, class_labels),
                        "weight": 1.0,
                    }
                )
    return rules


def attach_rule_weights(rules: List[Dict], stats: pd.DataFrame) -> List[Dict]:
    stats_by_id = {row["rule_id"]: row for _, row in stats.iterrows()}
    updated = []
    for rule in rules:
        copied = dict(rule)
        row = stats_by_id.get(rule["id"])
        if row is not None:
            copied["weight"] = float(max(0.05, row["quality"]))
            copied["support"] = int(row["support"])
            copied["precision"] = float(row["precision"])
        updated.append(copied)
    return updated


def generate_oulad_feature_rules(
    df: pd.DataFrame,
    features: Sequence[str],
    target_col: str,
    view: str,
    scope: str,
    class_labels: Sequence[int],
) -> List[Dict]:
    rules: List[Dict] = []
    for feature in features:
        series = df[feature]
        unique_values = sorted(series.dropna().unique().tolist())
        conditions = []
        if len(unique_values) <= 6:
            for value in unique_values:
                conditions.append(("==", value, f"{feature} == {value}"))
        else:
            quantiles = [1 / 3, 2 / 3]
            cuts = sorted(set(float(v) for v in series.quantile(quantiles).to_numpy()))
            if not cuts:
                continue
            conditions.append(("<=", cuts[0], f"{feature} <= {cuts[0]:.4f}"))
            for low, high in zip(cuts[:-1], cuts[1:]):
                if low == high:
                    continue
                conditions.append(("between", (low, high), f"{low:.4f} < {feature} <= {high:.4f}"))
            conditions.append((">", cuts[-1], f"{feature} > {cuts[-1]:.4f}"))
        for op, value, label in conditions:
            antecedent = {"kind": "feature", "feature": feature, "op": op, "value": value}
            temp_rule = {"antecedents": [antecedent]}
            mask = rule_covers(temp_rule, df)
            covered = df.loc[mask, target_col]
            if len(covered) == 0:
                continue
            predicted = _majority_class(covered, class_labels)
            belief = _class_belief(covered, class_labels)
            rule_id = f"{scope}_{view}_{len(rules):04d}"
            rules.append(
                {
                    "id": rule_id,
                    "scope": scope,
                    "view": view,
                    "description": label,
                    "antecedents": [antecedent],
                    "predicted_class": predicted,
                    "belief": belief,
                    "weight": 1.0,
                }
            )
    return rules
