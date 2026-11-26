from typing import Dict, List, Sequence, Tuple

import pandas as pd

from .config import OULAD_VIEWS, STRESS_VIEWS
from .inference import MultiViewHBRBEngine
from .rule_generation import (attach_rule_weights, generate_feature_rules,
                              generate_oulad_feature_rules, generate_upper_rules)
from .rule_statistics import compute_rule_statistics
from .submodular_selector import SubmodularWeights, select_rules


def build_multiview_model(
    train: pd.DataFrame,
    target_col: str,
    feature_groups: Dict[str, List[str]],
    class_labels: Sequence[int],
    feature_rule_generator,
    lower_mode: str,
    upper_mode: str,
    weights: SubmodularWeights,
    random_state: int,
    lower_budget: int = 8,
    upper_budget: int = 12,
    coverage_mode: str = "raw_coverage",
) -> Tuple[MultiViewHBRBEngine, Dict[str, List[Dict]], List[Dict], pd.DataFrame]:
    selected_lower: Dict[str, List[Dict]] = {}
    stats_frames = []
    all_lower_rules: Dict[str, List[Dict]] = {}
    for view, features in feature_groups.items():
        candidates = feature_rule_generator(train, features, target_col, view, "lower", class_labels)
        stats = compute_rule_statistics(candidates, train, target_col, class_labels)
        candidates = attach_rule_weights(candidates, stats)
        all_lower_rules[view] = candidates
        selected = select_rules(
            candidates,
            stats,
            budget=lower_budget,
            weights=weights,
            mode=lower_mode,
            random_state=random_state,
            coverage_mode=coverage_mode,
        )
        selected_lower[view] = selected
        stats_frames.append(stats)

    lower_only_engine = MultiViewHBRBEngine(
        feature_groups=feature_groups,
        lower_rules=selected_lower,
        upper_rules=[],
        class_labels=class_labels,
    )
    train_view_beliefs = lower_only_engine.view_beliefs(train)
    upper_df = lower_only_engine.upper_input_frame(train_view_beliefs)
    upper_candidates = generate_upper_rules(
        upper_df=upper_df,
        target=train[target_col],
        views=list(feature_groups.keys()),
        class_labels=class_labels,
    )
    upper_stats = compute_rule_statistics(
        upper_candidates,
        pd.concat([upper_df, train[[target_col]].reset_index(drop=True)], axis=1),
        target_col,
        class_labels,
    )
    upper_candidates = attach_rule_weights(upper_candidates, upper_stats)
    selected_upper = select_rules(
        upper_candidates,
        upper_stats,
        budget=upper_budget,
        weights=weights,
        mode=upper_mode,
        random_state=random_state,
        coverage_mode=coverage_mode,
    )
    stats_frames.append(upper_stats)

    model = MultiViewHBRBEngine(
        feature_groups=feature_groups,
        lower_rules=selected_lower,
        upper_rules=selected_upper,
        class_labels=class_labels,
    )
    return model, selected_lower, selected_upper, pd.concat(stats_frames, ignore_index=True)


def fit_model(train: pd.DataFrame, profile: str = "stress") -> MultiViewHBRBEngine:
    """Build the fixed hierarchy from preprocessed, labeled training rows."""
    if profile == "stress":
        groups, labels, target, coverage_weight = STRESS_VIEWS, [0, 1, 2], "stress_level", 1.0
        generator = generate_feature_rules
    elif profile == "oulad":
        groups, labels, target, coverage_weight = OULAD_VIEWS, [0, 1], "target", 0.3
        generator = generate_oulad_feature_rules
    else:
        raise ValueError("profile must be 'stress' or 'oulad'")
    fields = [field for features in groups.values() for field in features]
    train = train.loc[:, fields + [target]].reset_index(drop=True)
    model, _, _, _ = build_multiview_model(
        train=train, target_col=target, feature_groups=groups, class_labels=labels,
        feature_rule_generator=generator, lower_mode="submodular", upper_mode="submodular",
        weights=SubmodularWeights(lambda_cov=coverage_weight), random_state=42,
        lower_budget=8, upper_budget=12, coverage_mode="raw_coverage",
    )
    return model
