"""Statistical metrics, paired group bootstrap, exact McNemar, Holm-Bonferroni, and inconclusive checks."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

from mosca.seeds import rng_from_seed


def confusion_counts(
    y_true: Sequence[int | bool], y_pred: Sequence[int | bool]
) -> dict[str, int]:
    """Compute TP, FP, TN, FN for binary arrays."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": int(len(yt))}


def binary_classification_metrics(
    y_true: Sequence[int | bool],
    y_pred: Sequence[int | bool],
    y_score: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Compute recall, specificity, FPR, balanced accuracy, AUPRC, AUROC (None when undefined)."""
    counts = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn, n = counts["tp"], counts["fp"], counts["tn"], counts["fn"], counts["n"]
    pos_n = tp + fn
    neg_n = tn + fp

    recall = float(tp / pos_n) if pos_n > 0 else None
    specificity = float(tn / neg_n) if neg_n > 0 else None
    fpr = float(fp / neg_n) if neg_n > 0 else None
    if recall is not None and specificity is not None:
        balanced_accuracy: float | None = float(0.5 * (recall + specificity))
    else:
        balanced_accuracy = None

    auprc: float | None = None
    auroc: float | None = None
    if y_score is not None and n > 0 and len(y_score) == n and pos_n > 0 and neg_n > 0:
        valid_pairs = [
            (int(t), float(s))
            for t, s in zip(y_true, y_score)
            if s is not None and math.isfinite(float(s))
        ]
        if len(valid_pairs) == n:
            yt_arr = np.asarray([p[0] for p in valid_pairs], dtype=np.int64)
            ys_arr = np.asarray([p[1] for p in valid_pairs], dtype=np.float64)
            if len(np.unique(yt_arr)) == 2:
                auprc = float(average_precision_score(yt_arr, ys_arr))
                auroc = float(roc_auc_score(yt_arr, ys_arr))

    return {
        "n": n,
        "pos_n": pos_n,
        "neg_n": neg_n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "specificity": specificity,
        "fpr": fpr,
        "balanced_accuracy": balanced_accuracy,
        "auprc": auprc,
        "auroc": auroc,
    }


def balanced_accuracy_score_safe(
    y_true: Sequence[int | bool], y_pred: Sequence[int | bool]
) -> float | None:
    return binary_classification_metrics(y_true, y_pred)["balanced_accuracy"]


def latency_percentiles(samples_ns: Sequence[int | float]) -> dict[str, Any]:
    """Compute latency summary in milliseconds from nanosecond samples."""
    arr = np.asarray([float(x) for x in samples_ns if x is not None and math.isfinite(float(x))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ms = arr / 1e6
    return {
        "n": n,
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(np.mean(ms)),
        "min_ms": float(np.min(ms)),
        "max_ms": float(np.max(ms)),
    }


def paired_group_bootstrap_values(
    group_ids: Sequence[str],
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap CI resampling at the group/session level over scalar per-item values."""
    if not (len(group_ids) == len(values_a) == len(values_b)):
        raise ValueError("group_ids, values_a, values_b must have equal length")
    if len(group_ids) == 0:
        return {
            "n_items": 0,
            "n_groups": 0,
            "n_resamples": n_resamples,
            "point_a": None,
            "point_b": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
        }

    grouped_a: dict[str, list[float]] = defaultdict(list)
    grouped_b: dict[str, list[float]] = defaultdict(list)
    for g, va, vb in zip(group_ids, values_a, values_b):
        key = str(g)
        grouped_a[key].append(float(va))
        grouped_b[key].append(float(vb))

    unique_groups = sorted(grouped_a.keys())
    g_a = np.asarray([np.mean(grouped_a[g]) for g in unique_groups], dtype=np.float64)
    g_b = np.asarray([np.mean(grouped_b[g]) for g in unique_groups], dtype=np.float64)
    n_groups = len(unique_groups)

    point_a = float(np.mean(g_a))
    point_b = float(np.mean(g_b))
    delta = float(point_a - point_b)

    rng = rng_from_seed(seed)
    idx = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    boot_deltas = np.mean(g_a[idx] - g_b[idx], axis=1)
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    return {
        "n_items": len(group_ids),
        "n_groups": n_groups,
        "n_resamples": int(n_resamples),
        "point_a": point_a,
        "point_b": point_b,
        "delta": delta,
        "ci_low": float(np.percentile(boot_deltas, q_low)),
        "ci_high": float(np.percentile(boot_deltas, q_high)),
    }


def paired_group_bootstrap_metric(
    group_ids: Sequence[str],
    y_true: Sequence[int | bool],
    pred_a: Sequence[int | bool],
    pred_b: Sequence[int | bool],
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired group bootstrap resampling whole groups and computing metric_fn(A) - metric_fn(B)."""
    if not (len(group_ids) == len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("All input sequences must have equal length")
    if len(group_ids) == 0:
        return {
            "n_items": 0,
            "n_groups": 0,
            "n_resamples": n_resamples,
            "point_a": None,
            "point_b": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "valid_resamples": 0,
        }

    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)

    group_indices: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids):
        group_indices[str(g)].append(i)
    unique_groups = sorted(group_indices.keys())
    blocks = [np.asarray(group_indices[g], dtype=np.int64) for g in unique_groups]
    n_groups = len(blocks)

    point_a = metric_fn(yt, pa)
    point_b = metric_fn(yt, pb)
    delta = (float(point_a) - float(point_b)) if (point_a is not None and point_b is not None) else None

    rng = rng_from_seed(seed)
    boot_deltas: list[float] = []
    for _ in range(n_resamples):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        sel = np.concatenate([blocks[g_idx] for g_idx in sampled_groups])
        ma = metric_fn(yt[sel], pa[sel])
        mb = metric_fn(yt[sel], pb[sel])
        if ma is not None and mb is not None and math.isfinite(ma) and math.isfinite(mb):
            boot_deltas.append(float(ma - mb))

    if not boot_deltas:
        ci_low = None
        ci_high = None
    else:
        arr = np.asarray(boot_deltas, dtype=np.float64)
        ci_low = float(np.percentile(arr, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "n_items": len(group_ids),
        "n_groups": n_groups,
        "n_resamples": int(n_resamples),
        "valid_resamples": len(boot_deltas),
        "point_a": float(point_a) if point_a is not None else None,
        "point_b": float(point_b) if point_b is not None else None,
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def exact_mcnemar(
    a_correct: Sequence[bool | int], b_correct: Sequence[bool | int]
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary correctness indicators."""
    if len(a_correct) != len(b_correct):
        raise ValueError("a_correct and b_correct must have equal length")
    n = len(a_correct)
    if n == 0:
        return {"n": 0, "a_only_correct": 0, "b_only_correct": 0, "both_correct": 0, "both_wrong": 0, "p_value": None}

    a_arr = np.asarray(a_correct, dtype=bool)
    b_arr = np.asarray(b_correct, dtype=bool)
    a_only = int(np.sum(a_arr & ~b_arr))
    b_only = int(np.sum(~a_arr & b_arr))
    both_ok = int(np.sum(a_arr & b_arr))
    both_bad = int(np.sum(~a_arr & ~b_arr))

    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(a_only, b_only), n=discordant, p=0.5, alternative="two-sided").pvalue)

    return {
        "n": n,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "p_value": p_val,
    }


def exact_mcnemar_from_preds(
    y_true: Sequence[int | bool],
    pred_a: Sequence[int | bool],
    pred_b: Sequence[int | bool],
) -> dict[str, Any]:
    """Exact McNemar test comparing two classifiers against ground-truth binary labels."""
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a, pred_b must have equal length")
    a_ok = [bool(int(t) == int(pa)) for t, pa in zip(y_true, pred_a)]
    b_ok = [bool(int(t) == int(pb)) for t, pb in zip(y_true, pred_b)]
    return exact_mcnemar(a_ok, b_ok)


def holm_bonferroni(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values preserving None positions."""
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out

    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adj)
        out[orig_idx] = float(running_max)
    return out


def evaluate_rewired_contrast(
    group_ids: Sequence[str],
    candidate_values: Sequence[float],
    rewired_values_by_seed: dict[str, Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare candidate against median across rewiring seeds per unit with group bootstrap CI."""
    if not rewired_values_by_seed:
        return {
            "n_items": len(candidate_values),
            "n_groups": len(set(group_ids)),
            "n_rewire_seeds": 0,
            "per_seed_means": {},
            "candidate_point": None,
            "rewired_median_point": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
        }
    n = len(candidate_values)
    seed_names = sorted(rewired_values_by_seed.keys())
    matrix = np.asarray([rewired_values_by_seed[s] for s in seed_names], dtype=np.float64)
    if matrix.shape != (len(seed_names), n):
        raise ValueError(f"Expected shape {(len(seed_names), n)}, got {matrix.shape}")

    per_seed_means = {s: float(np.mean(rewired_values_by_seed[s])) for s in seed_names}
    per_unit_median = np.median(matrix, axis=0)
    boot = paired_group_bootstrap_values(
        group_ids,
        candidate_values,
        per_unit_median.tolist(),
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
    )
    return {
        **boot,
        "n_rewire_seeds": len(seed_names),
        "per_seed_means": per_seed_means,
        "candidate_point": boot["point_a"],
        "rewired_median_point": boot["point_b"],
    }


@dataclass
class VerdictAssessment:
    verdict: str  # "passes" | "fails" | "inconclusive"
    n: int
    missing_families: list[str] = field(default_factory=list)
    under_sampled_families: dict[str, int] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "n": self.n,
            "missing_families": self.missing_families,
            "under_sampled_families": self.under_sampled_families,
            "reasons": self.reasons,
        }


def assess_contrast_verdict(
    *,
    family_counts: dict[str, int],
    required_families: Sequence[str],
    min_family_n: int,
    delta: float | None,
    ci_low: float | None,
    ci_high: float | None,
    merit_margin: float = 0.0,
    mode: str = "superiority",  # "superiority" (delta >= margin and ci_low > ci_floor) or "non_inferiority" (ci_low >= margin)
    ci_floor: float = 0.0,
    control_valid: bool = True,
) -> VerdictAssessment:
    """Evaluate pass/fail/inconclusive according to SPEC §4.4.3."""
    total_n = int(sum(family_counts.values()))
    missing = [f for f in required_families if family_counts.get(f, 0) == 0]
    under_sampled = {
        f: family_counts[f]
        for f in required_families
        if 0 < family_counts.get(f, 0) < min_family_n
    }

    reasons: list[str] = []
    if total_n == 0:
        reasons.append("empty_cases:n=0")
    if missing:
        reasons.append(f"missing_families:{','.join(missing)}")
    if under_sampled:
        reasons.append(f"under_sampled_families:{under_sampled}")
    if not control_valid:
        reasons.append("invalid_or_degenerate_control")
    if delta is None or ci_low is None or ci_high is None:
        reasons.append("missing_point_or_ci")

    if reasons:
        return VerdictAssessment(
            verdict="inconclusive",
            n=total_n,
            missing_families=missing,
            under_sampled_families=under_sampled,
            reasons=reasons,
        )

    assert delta is not None and ci_low is not None and ci_high is not None

    if mode == "superiority":
        # Merit criterion: point estimate >= merit_margin AND lower CI bound > ci_floor.
        # If CI crosses either ci_floor or merit_margin when point >= merit_margin (or crosses merit_margin when point < merit_margin):
        if delta >= merit_margin and ci_low > ci_floor:
            return VerdictAssessment(verdict="passes", n=total_n)
        if ci_high < merit_margin and ci_high <= ci_floor:
            return VerdictAssessment(
                verdict="fails",
                n=total_n,
                reasons=[f"below_merit_and_floor:delta={delta:.4f},ci=[{ci_low:.4f},{ci_high:.4f}]"],
            )
        # CI crosses the threshold/margin -> inconclusive
        if (ci_low <= ci_floor <= ci_high) or (ci_low <= merit_margin <= ci_high):
            return VerdictAssessment(
                verdict="inconclusive",
                n=total_n,
                reasons=[f"ci_crosses_margin:delta={delta:.4f},ci=[{ci_low:.4f},{ci_high:.4f}],margin={merit_margin}"],
            )
        return VerdictAssessment(
            verdict="fails",
            n=total_n,
            reasons=[f"below_merit_margin:delta={delta:.4f},ci=[{ci_low:.4f},{ci_high:.4f}]"],
        )

    if mode == "non_inferiority":
        if ci_low >= merit_margin:
            return VerdictAssessment(verdict="passes", n=total_n)
        if ci_high < merit_margin:
            return VerdictAssessment(
                verdict="fails",
                n=total_n,
                reasons=[f"inferior_to_margin:ci_high={ci_high:.4f}<{merit_margin}"],
            )
        return VerdictAssessment(
            verdict="inconclusive",
            n=total_n,
            reasons=[f"ci_crosses_equivalence_margin:ci=[{ci_low:.4f},{ci_high:.4f}],margin={merit_margin}"],
        )

    raise ValueError(f"Unknown verdict mode: {mode!r}")


def paired_group_bootstrap_diff(
    group_ids: Sequence[str],
    cand_values: Sequence[float],
    base_values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired cluster/group bootstrap CI for `mean(cand) - mean(base)` resampling group blocks."""
    if not (len(group_ids) == len(cand_values) == len(base_values)):
        raise ValueError("group_ids, cand_values, base_values must have equal length")
    if len(group_ids) == 0:
        return {
            "n_items": 0,
            "n_groups": 0,
            "total_resamples": int(n_resamples),
            "valid_resamples": 0,
            "point_cand": None,
            "point_base": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
        }

    cand_arr = np.asarray([float(v) for v in cand_values], dtype=np.float64)
    base_arr = np.asarray([float(v) for v in base_values], dtype=np.float64)

    group_indices: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(group_ids):
        group_indices[str(g)].append(idx)

    unique_groups = sorted(group_indices.keys())
    n_groups = len(unique_groups)
    g_sum_c = np.asarray([np.sum(cand_arr[group_indices[g]]) for g in unique_groups], dtype=np.float64)
    g_sum_b = np.asarray([np.sum(base_arr[group_indices[g]]) for g in unique_groups], dtype=np.float64)
    g_cnt = np.asarray([len(group_indices[g]) for g in unique_groups], dtype=np.float64)

    point_cand = float(np.mean(cand_arr))
    point_base = float(np.mean(base_arr))
    delta = float(point_cand - point_base)

    rng = rng_from_seed(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    denom_cnt = np.sum(g_cnt[idx_mat], axis=1)
    boot_cand = np.sum(g_sum_c[idx_mat], axis=1) / denom_cnt
    boot_base = np.sum(g_sum_b[idx_mat], axis=1) / denom_cnt
    boot_diffs = boot_cand - boot_base

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    return {
        "n_items": len(group_ids),
        "n_groups": n_groups,
        "total_resamples": int(n_resamples),
        "valid_resamples": int(n_resamples),
        "point_cand": point_cand,
        "point_base": point_base,
        "delta": delta,
        "ci_low": float(np.percentile(boot_diffs, q_low)),
        "ci_high": float(np.percentile(boot_diffs, q_high)),
    }


def paired_group_bootstrap_ratio(
    group_ids: Sequence[str],
    cand_values: Sequence[float],
    base_values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired group bootstrap CI for relative reduction `1 - mean(cand) / mean(base)`."""
    if not (len(group_ids) == len(cand_values) == len(base_values)):
        raise ValueError("group_ids, cand_values, base_values must have equal length")
    if len(group_ids) == 0:
        return {
            "n_items": 0,
            "n_groups": 0,
            "total_resamples": int(n_resamples),
            "valid_resamples": 0,
            "point_cand": None,
            "point_base": None,
            "relative_reduction": None,
            "ci_low": None,
            "ci_high": None,
            "abs_diff": None,
            "abs_ci_low": None,
            "abs_ci_high": None,
            "zero_denominator": False,
        }

    cand_arr = np.asarray([float(v) for v in cand_values], dtype=np.float64)
    base_arr = np.asarray([float(v) for v in base_values], dtype=np.float64)

    group_indices: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(group_ids):
        group_indices[str(g)].append(idx)

    unique_groups = sorted(group_indices.keys())
    n_groups = len(unique_groups)
    g_sum_c = np.asarray([np.sum(cand_arr[group_indices[g]]) for g in unique_groups], dtype=np.float64)
    g_sum_b = np.asarray([np.sum(base_arr[group_indices[g]]) for g in unique_groups], dtype=np.float64)
    g_cnt = np.asarray([len(group_indices[g]) for g in unique_groups], dtype=np.float64)

    point_cand = float(np.mean(cand_arr))
    point_base = float(np.mean(base_arr))
    abs_diff = float(point_cand - point_base)

    rng = rng_from_seed(seed)
    idx_mat = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    denom_cnt = np.sum(g_cnt[idx_mat], axis=1)
    boot_cand = np.sum(g_sum_c[idx_mat], axis=1) / denom_cnt
    boot_base = np.sum(g_sum_b[idx_mat], axis=1) / denom_cnt
    boot_abs = boot_cand - boot_base

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    abs_ci_low = float(np.percentile(boot_abs, q_low))
    abs_ci_high = float(np.percentile(boot_abs, q_high))

    if point_base <= 0.0:
        return {
            "n_items": len(group_ids),
            "n_groups": n_groups,
            "total_resamples": int(n_resamples),
            "valid_resamples": 0,
            "point_cand": point_cand,
            "point_base": point_base,
            "relative_reduction": None,
            "ci_low": None,
            "ci_high": None,
            "abs_diff": abs_diff,
            "abs_ci_low": abs_ci_low,
            "abs_ci_high": abs_ci_high,
            "zero_denominator": True,
        }

    relative_reduction = float(1.0 - (point_cand / point_base))
    valid_mask = boot_base > 0.0
    valid_resamples = int(np.sum(valid_mask))
    if valid_resamples > 0:
        boot_ratios = 1.0 - (boot_cand[valid_mask] / boot_base[valid_mask])
        ci_low: float | None = float(np.percentile(boot_ratios, q_low))
        ci_high: float | None = float(np.percentile(boot_ratios, q_high))
    else:
        ci_low = None
        ci_high = None

    return {
        "n_items": len(group_ids),
        "n_groups": n_groups,
        "total_resamples": int(n_resamples),
        "valid_resamples": valid_resamples,
        "point_cand": point_cand,
        "point_base": point_base,
        "relative_reduction": relative_reduction,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "abs_diff": abs_diff,
        "abs_ci_low": abs_ci_low,
        "abs_ci_high": abs_ci_high,
        "zero_denominator": False,
    }


def paired_exact_binary_diff(
    group_ids: Sequence[str],
    cand_correct: Sequence[bool | int | float],
    base_correct: Sequence[bool | int | float],
) -> dict[str, Any]:
    """Paired exact binomial sign test over group-reduced correctness contrasts."""
    if not (len(group_ids) == len(cand_correct) == len(base_correct)):
        raise ValueError("group_ids, cand_correct, base_correct must have equal length")
    if len(group_ids) == 0:
        return {
            "n_items": 0,
            "n_groups": 0,
            "cand_better_groups": 0,
            "base_better_groups": 0,
            "tied_groups": 0,
            "delta_group_mean": None,
            "delta_item_mean": None,
            "p_value": None,
        }

    grouped_c: dict[str, list[float]] = defaultdict(list)
    grouped_b: dict[str, list[float]] = defaultdict(list)
    for g, c_val, b_val in zip(group_ids, cand_correct, base_correct):
        key = str(g)
        grouped_c[key].append(float(c_val))
        grouped_b[key].append(float(b_val))

    unique_groups = sorted(grouped_c.keys())
    g_c = np.asarray([np.mean(grouped_c[g]) for g in unique_groups], dtype=np.float64)
    g_b = np.asarray([np.mean(grouped_b[g]) for g in unique_groups], dtype=np.float64)

    cand_better = int(np.sum(g_c > (g_b + 1e-12)))
    base_better = int(np.sum(g_b > (g_c + 1e-12)))
    tied = int(len(unique_groups) - cand_better - base_better)
    discordant = cand_better + base_better
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(cand_better, base_better), n=discordant, p=0.5, alternative="two-sided").pvalue)

    cand_all = np.asarray([float(v) for v in cand_correct], dtype=np.float64)
    base_all = np.asarray([float(v) for v in base_correct], dtype=np.float64)
    return {
        "n_items": len(group_ids),
        "n_groups": len(unique_groups),
        "cand_better_groups": cand_better,
        "base_better_groups": base_better,
        "tied_groups": tied,
        "delta_group_mean": float(np.mean(g_c - g_b)),
        "delta_item_mean": float(np.mean(cand_all - base_all)),
        "p_value": p_val,
    }
