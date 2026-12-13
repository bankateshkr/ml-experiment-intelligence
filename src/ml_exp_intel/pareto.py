"""Exact deterministic Pareto frontier for multi-objective ML trade-offs (e.g., Dice vs Latency)."""
from __future__ import annotations

from typing import Any
from ml_exp_intel.schemas import METRIC_DIRECTIONS, RunRecord


def _better_or_equal(v1: float, v2: float, direction: str) -> bool:
    return v1 >= v2 if direction == "higher" else v1 <= v2


def _strictly_better(v1: float, v2: float, direction: str) -> bool:
    return v1 > v2 if direction == "higher" else v1 < v2


def compute_pareto_frontier(
    runs: list[RunRecord],
    quality_metric: str = "dice",
    cost_metric: str = "latency_ms",
) -> dict[str, Any]:
    """Identify all non-dominated runs trading off quality_metric against cost_metric."""
    for m in (quality_metric, cost_metric):
        if m not in METRIC_DIRECTIONS:
            raise ValueError(f"Unsupported metric '{m}'. Allowed: {sorted(METRIC_DIRECTIONS)}")

    q_dir = METRIC_DIRECTIONS[quality_metric]
    c_dir = METRIC_DIRECTIONS[cost_metric]

    valid: list[RunRecord] = []
    excluded: list[dict[str, str]] = []
    for r in runs:
        if r.metrics.get(quality_metric) is None or r.metrics.get(cost_metric) is None:
            excluded.append({"run_id": r.run_id, "reason": f"missing {quality_metric} or {cost_metric}"})
        else:
            valid.append(r)

    frontier: list[dict[str, Any]] = []
    dominated: list[dict[str, Any]] = []

    for cand in valid:
        cq = cand.metrics[quality_metric]
        cc = cand.metrics[cost_metric]
        dominated_by: list[str] = []

        for other in valid:
            if other.run_id == cand.run_id:
                continue
            oq = other.metrics[quality_metric]
            oc = other.metrics[cost_metric]
            if (
                _better_or_equal(oq, cq, q_dir)  # type: ignore[arg-type]
                and _better_or_equal(oc, cc, c_dir)  # type: ignore[arg-type]
                and (_strictly_better(oq, cq, q_dir) or _strictly_better(oc, cc, c_dir))  # type: ignore[arg-type]
            ):
                dominated_by.append(other.run_id)

        entry = {
            "run_id": cand.run_id,
            "model_arch": cand.model_arch,
            "input_size": cand.config.get("input_size"),
            quality_metric: cq,
            cost_metric: cc,
        }
        if dominated_by:
            entry["dominated_by"] = dominated_by
            dominated.append(entry)
        else:
            frontier.append(entry)

    # Sort frontier from lowest cost to highest cost for clean presentation
    frontier.sort(key=lambda x: x[cost_metric])
    return {
        "objectives": {quality_metric: q_dir, cost_metric: c_dir},
        "frontier": frontier,
        "dominated": dominated,
        "excluded": excluded,
    }