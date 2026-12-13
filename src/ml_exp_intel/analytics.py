"""Pure, deterministic experiment analytics: loading, ranking, diffs, and regression checks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_exp_intel.schemas import METRIC_DIRECTIONS, RunRecord


def load_runs(runs_dir: str | Path = "data/runs") -> list[RunRecord]:
    """Load and strictly validate all JSON run records from disk. Rejects duplicate run_ids."""
    path = Path(runs_dir)
    if not path.exists():
        raise FileNotFoundError(f"Runs directory not found: {path}")

    records: list[RunRecord] = []
    seen_ids: set[str] = set()
    for fp in sorted(path.glob("*.json")):
        rec = RunRecord.model_validate_json(fp.read_text(encoding="utf-8"))
        if rec.run_id in seen_ids:
            raise ValueError(f"Duplicate run_id detected: '{rec.run_id}' in {fp.name}")
        seen_ids.add(rec.run_id)
        records.append(rec)
    return records


def rank_runs(
    runs: list[RunRecord],
    metric: str,
    top_n: int = 5,
    model_arch: str | None = None,
    max_latency_ms: float | None = None,
) -> dict[str, Any]:
    """Rank runs by a supported metric with optional architecture and latency constraints."""
    if metric not in METRIC_DIRECTIONS:
        raise ValueError(f"Unsupported metric '{metric}'. Allowed: {sorted(METRIC_DIRECTIONS)}")

    direction = METRIC_DIRECTIONS[metric]
    eligible: list[RunRecord] = []
    excluded: list[dict[str, str]] = []

    for r in runs:
        if model_arch and r.model_arch != model_arch:
            continue
        val = r.metrics.get(metric)
        lat = r.metrics.get("latency_ms")
        if val is None:
            excluded.append({"run_id": r.run_id, "reason": f"missing metric '{metric}'"})
            continue
        if max_latency_ms is not None and (lat is None or lat > max_latency_ms):
            excluded.append({"run_id": r.run_id, "reason": f"latency {lat} ms exceeds limit {max_latency_ms} ms"})
            continue
        eligible.append(r)

    reverse = direction == "higher"
    # Deterministic tie-breaker: sort by run_id ascending when metric values match
    eligible.sort(key=lambda r: (r.metrics[metric], r.run_id), reverse=reverse)  # type: ignore[arg-type]

    return {
        "metric": metric,
        "direction": direction,
        "filters": {"model_arch": model_arch, "max_latency_ms": max_latency_ms},
        "ranked": [
            {
                "rank": idx + 1,
                "run_id": r.run_id,
                "model_arch": r.model_arch,
                "input_size": r.config.get("input_size"),
                metric: r.metrics[metric],
                "latency_ms": r.metrics.get("latency_ms"),
                "peak_memory_mb": r.metrics.get("peak_memory_mb"),
            }
            for idx, r in enumerate(eligible[:top_n])
        ],
        "excluded": excluded,
    }


def compare_runs(runs: list[RunRecord], run_id_a: str, run_id_b: str) -> dict[str, Any]:
    """Compute exact metric deltas (B minus A), config diffs, and fairness warnings."""
    by_id = {r.run_id: r for r in runs}
    missing = [rid for rid in (run_id_a, run_id_b) if rid not in by_id]
    if missing:
        raise KeyError(f"Unknown run_id(s): {missing}. Available: {sorted(by_id)}")

    a, b = by_id[run_id_a], by_id[run_id_b]
    warnings: list[str] = []
    if a.dataset != b.dataset:
        warnings.append(f"Dataset mismatch: '{a.dataset}' vs '{b.dataset}'.")
    if a.environment.get("device") != b.environment.get("device"):
        warnings.append(
            f"Hardware mismatch: '{a.environment.get('device')}' vs '{b.environment.get('device')}'. "
            "Latency comparison is not apples-to-apples."
        )
    if a.seed != b.seed:
        warnings.append(f"Different random seeds ({a.seed} vs {b.seed}); small deltas may be noise.")

    all_metrics = sorted(set(a.metrics) | set(b.metrics))
    metric_deltas: dict[str, Any] = {}
    for m in all_metrics:
        va, vb = a.metrics.get(m), b.metrics.get(m)
        if va is None or vb is None:
            metric_deltas[m] = {"run_a": va, "run_b": vb, "delta_b_minus_a": None, "rel_pct": None}
            continue
        abs_delta = round(vb - va, 6)
        rel_pct = round(((vb - va) / va) * 100.0, 2) if va != 0 else None
        direction = METRIC_DIRECTIONS.get(m)
        improved = None
        if direction == "higher":
            improved = vb > va
        elif direction == "lower":
            improved = vb < va
        metric_deltas[m] = {
            "run_a": va,
            "run_b": vb,
            "delta_b_minus_a": abs_delta,
            "rel_pct": rel_pct,
            "improved": improved,
        }

    all_cfg_keys = sorted(set(a.config) | set(b.config))
    config_diffs = {
        k: {"run_a": a.config.get(k), "run_b": b.config.get(k)}
        for k in all_cfg_keys
        if a.config.get(k) != b.config.get(k)
    }
    if a.model_arch != b.model_arch:
        config_diffs["model_arch"] = {"run_a": a.model_arch, "run_b": b.model_arch}

    return {
        "run_a": run_id_a,
        "run_b": run_id_b,
        "metric_deltas": metric_deltas,
        "config_diffs": config_diffs,
        "warnings": warnings,
    }


def check_regressions(
    runs: list[RunRecord],
    baseline_run_id: str,
    metric: str = "dice",
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Flag any run whose metric regressed beyond `tolerance` compared to a baseline run."""
    if metric not in METRIC_DIRECTIONS:
        raise ValueError(f"Unsupported metric '{metric}'.")
    by_id = {r.run_id: r for r in runs}
    if baseline_run_id not in by_id:
        raise KeyError(f"Unknown baseline_run_id: '{baseline_run_id}'")

    base = by_id[baseline_run_id]
    base_val = base.metrics.get(metric)
    if base_val is None:
        raise ValueError(f"Baseline run '{baseline_run_id}' is missing metric '{metric}'.")

    direction = METRIC_DIRECTIONS[metric]
    regressions = []
    for r in runs:
        if r.run_id == baseline_run_id:
            continue
        val = r.metrics.get(metric)
        if val is None:
            continue
        delta = round(val - base_val, 6)
        is_regression = (delta < -tolerance) if direction == "higher" else (delta > tolerance)
        if is_regression:
            regressions.append({
                "run_id": r.run_id,
                "baseline_value": base_val,
                "run_value": val,
                "delta": delta,
            })

    return {
        "baseline_run_id": baseline_run_id,
        "metric": metric,
        "tolerance": tolerance,
        "regressions_found": regressions,
    }