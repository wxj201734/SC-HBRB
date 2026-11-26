from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from .rule_statistics import pairwise_conflict


@dataclass
class SubmodularWeights:
    lambda_cov: float = 0.3
    lambda_class: float = 1.5
    lambda_quality: float = 0.8
    lambda_error: float = 1.0
    lambda_boundary: float = 0.5
    lambda_conflict: float = 0.5
    lambda_complexity: float = 0.05
    residual_bonus: float = 0.2

class SubmodularRuleSelector:
    def __init__(
        self,
        weights: Optional[SubmodularWeights] = None,
        random_state: int = 42,
        coverage_mode: str = "raw_coverage",
    ):
        self.weights = weights or SubmodularWeights()
        self.random_state = random_state
        self.coverage_mode = coverage_mode

    def compute_objective(
        self,
        rule: Dict,
        row: pd.Series,
        selected_rules: List[Dict],
        covered: Set[int],
        correctly_covered: Set[int],
    ) -> float:
        coverage_score = self._coverage_score(row, covered, correctly_covered)
        quality_gain = float(row["quality"])
        error_gain = float(row.get("net_gain", 0.0))
        boundary_gain = float(row.get("boundary_gain", 0.0))
        complexity_penalty = float(row["complexity"])
        conflict_penalty = pairwise_conflict(rule, selected_rules)
        residual_score = self.weights.residual_bonus if row.get("residual_type", "base") != "base" else 0.0
        return (
            self.weights.lambda_cov * coverage_score
            + self.weights.lambda_quality * quality_gain
            + self.weights.lambda_error * error_gain
            + self.weights.lambda_boundary * boundary_gain
            + residual_score
            - self.weights.lambda_conflict * conflict_penalty
            - self.weights.lambda_complexity * complexity_penalty
        )

    def _coverage_score(
        self,
        row: pd.Series,
        covered: Set[int],
        correctly_covered: Set[int],
    ) -> float:
        rule_covered = set(row["covered_indices"])
        correct = set(row.get("correct_indices", []))
        if self.coverage_mode == "raw_coverage":
            return float(len(rule_covered - covered))
        raise ValueError(f"Unsupported coverage_mode: {self.coverage_mode}")

    def select(
        self,
        rules: List[Dict],
        stats: pd.DataFrame,
        budget: int,
        mode: str = "submodular",
        coverage_mode: Optional[str] = None,
    ) -> List[Dict]:
        if not rules or budget <= 0:
            return []
        budget = min(budget, len(rules))
        stats_by_id = {row["rule_id"]: row for _, row in stats.iterrows()}

        if mode != "submodular":
            raise ValueError(f"Unsupported selection mode: {mode}")

        selected: List[Dict] = []
        selected_ids = set()
        covered = set()
        correctly_covered = set()
        class_covered = {}
        original_coverage_mode = self.coverage_mode
        if coverage_mode is not None:
            self.coverage_mode = coverage_mode

        while len(selected) < budget:
            best_rule = None
            best_gain = None
            for rule in rules:
                if rule["id"] in selected_ids:
                    continue
                row = stats_by_id[rule["id"]]
                rule_covered = set(row["covered_indices"])

                class_gain = 0.0
                for cls, count in row["class_coverage"].items():
                    previous = class_covered.get(int(cls), 0)
                    class_gain += max(int(count) - previous, 0)

                gain = self.compute_objective(
                    rule=rule,
                    row=row,
                    selected_rules=selected,
                    covered=covered,
                    correctly_covered=correctly_covered,
                ) + self.weights.lambda_class * class_gain
                if best_gain is None or gain > best_gain:
                    best_gain = gain
                    best_rule = rule
            if best_rule is None:
                break
            selected.append(best_rule)
            selected_ids.add(best_rule["id"])
            row = stats_by_id[best_rule["id"]]
            covered |= set(row["covered_indices"])
            correctly_covered |= set(row.get("correct_indices", []))
            for cls, count in row["class_coverage"].items():
                class_covered[int(cls)] = max(class_covered.get(int(cls), 0), int(count))
        self.coverage_mode = original_coverage_mode
        return selected


def select_rules(
    rules: List[Dict],
    stats: pd.DataFrame,
    budget: int,
    weights: Optional[SubmodularWeights] = None,
    mode: str = "submodular",
    random_state: int = 42,
    coverage_mode: str = "raw_coverage",
) -> List[Dict]:
    return SubmodularRuleSelector(
        weights=weights, random_state=random_state, coverage_mode=coverage_mode
    ).select(
        rules=rules, stats=stats, budget=budget, mode=mode, coverage_mode=coverage_mode
    )
