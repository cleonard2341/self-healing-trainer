"""Benchmarks, regression detection, and drift detection."""

from self_healing_trainer.eval import (
    BenchmarkSuite,
    DriftDetector,
    DriftType,
    RegressionDetector,
    RegressionSeverity,
)


def test_benchmark_suite_scores_a_copying_model():
    suite = BenchmarkSuite(generate_fn=lambda prompt: f"Answer: {prompt}")
    result = suite.run(benchmark_names=["instruction_following"])

    assert result.benchmark_results
    assert 0.0 <= result.overall_score <= 1.0
    assert suite.list_benchmarks()


def test_regression_detector_marks_a_large_drop():
    detector = RegressionDetector()
    report = detector.detect(
        before_scores={"math": 0.9, "code": 0.8},
        after_scores={"math": 0.2, "code": 0.95},
        critical_tasks=["math"],
    )

    assert report.overall_regression is True
    assert report.regressions
    assert report.regressions[0].task_or_benchmark == "math"
    assert report.regressions[0].severity in {
        RegressionSeverity.SEVERE,
        RegressionSeverity.CATASTROPHIC,
    }
    assert any(item.task_or_benchmark == "code" for item in report.improvements)


def test_drift_detector_flags_a_style_change():
    baseline = [
        "Photosynthesis converts light into chemical energy in plants.",
        "Cells use mitochondria to produce ATP.",
    ]
    drifted = [
        "OK!!! BUY NOW!!! " + ("wow " * 40),
        "CLICK HERE!!! " + ("free " * 40),
    ]
    detector = DriftDetector(baseline_outputs=baseline, drift_threshold=0.05)
    report = detector.detect(drifted)

    assert report.has_drift is True
    assert report.drifts
    assert any(item.drift_type == DriftType.VERBOSITY for item in report.drifts) or report.overall_severity
