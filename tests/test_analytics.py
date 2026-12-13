import pytest
from pydantic import ValidationError

from ml_exp_intel.analytics import check_regressions, compare_runs, rank_runs
from ml_exp_intel.pareto import compute_pareto_frontier
from ml_exp_intel.schemas import RunRecord


def _make_run(run_id: str, arch: str, dice: float | None, latency: float | None, lr: float = 1e-3, device: str = "Tesla T4") -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task="semantic_segmentation",
        dataset="Oxford-IIIT Pet",
        model_arch=arch,
        seed=42,
        config={"input_size": 128, "lr": lr},
        metrics={"dice": dice, "latency_ms": latency},
        environment={"device": device},
    )


def test_schema_rejects_out_of_bounds_dice():
    with pytest.raises(ValidationError):
        _make_run("bad-run", "compact_unet", dice=1.25, latency=3.0)


def test_rank_runs_respects_direction_and_latency_cap():
    runs = [
        _make_run("r1", "compact_unet", 0.90, 9.0),
        _make_run("r2", "mobilenetv2_unet", 0.87, 3.2),
        _make_run("r3", "compact_unet", None, 2.0),  # missing dice -> excluded
    ]
    res = rank_runs(runs, metric="dice", max_latency_ms=5.0)
    assert [r["run_id"] for r in res["ranked"]] == ["r2"]
    assert len(res["excluded"]) == 2


def test_compare_runs_emits_hardware_warning_and_exact_deltas():
    runs = [
        _make_run("base", "compact_unet", 0.85, 4.0, lr=1e-3, device="Tesla T4"),
        _make_run("cand", "compact_unet", 0.65, 20.0, lr=1e-2, device="CPU"),
    ]
    res = compare_runs(runs, "base", "cand")
    assert res["metric_deltas"]["dice"]["delta_b_minus_a"] == -0.2
    assert res["metric_deltas"]["dice"]["improved"] is False
    assert "lr" in res["config_diffs"]
    assert any("Hardware mismatch" in w for w in res["warnings"])


def test_pareto_frontier_separates_optimal_and_dominated_runs():
    runs = [
        _make_run("fast", "mobilenetv2_unet", 0.84, 2.1),
        _make_run("sweet", "mobilenetv2_unet", 0.88, 3.4),
        _make_run("best_q", "compact_unet", 0.90, 8.5),
        _make_run("dom", "compact_unet", 0.86, 4.8),  # dominated by 'sweet'
    ]
    res = compute_pareto_frontier(runs, quality_metric="dice", cost_metric="latency_ms")
    assert [r["run_id"] for r in res["frontier"]] == ["fast", "sweet", "best_q"]
    assert [r["run_id"] for r in res["dominated"]] == ["dom"]
    assert res["dominated"][0]["dominated_by"] == ["sweet"]


def test_check_regressions_flags_lr_drop():
    runs = [
        _make_run("base", "compact_unet", 0.86, 4.5, lr=1e-3),
        _make_run("lr_bad", "compact_unet", 0.62, 4.5, lr=1e-2),
    ]
    res = check_regressions(runs, baseline_run_id="base", metric="dice", tolerance=0.02)
    assert len(res["regressions_found"]) == 1
    assert res["regressions_found"][0]["run_id"] == "lr_bad"