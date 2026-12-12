"""Scorer, comparator, and diagnoser."""

from self_healing_trainer.critic import Comparator, Diagnoser, Scorer, ScoringDimension


def test_heuristic_scorer_prefers_a_direct_answer():
    scorer = Scorer()
    helpful = scorer.score(
        "What is 2 + 2?",
        "2 + 2 equals 4.",
        reference="4",
    )
    empty = scorer.score("What is 2 + 2?", "")

    assert 0.0 <= helpful.overall <= 1.0
    assert helpful.overall > empty.overall
    assert helpful.is_acceptable(0.2)
    assert isinstance(helpful.worst_dimension()[0], ScoringDimension)
    assert len(scorer.score_history) == 2


def test_comparator_flags_a_clear_regression():
    comparator = Comparator(min_samples=2, regression_threshold=-0.05)
    prompts = [
        {"prompt": "Name a primary color."},
        {"prompt": "What is the capital of France?"},
    ]
    before = [
        "A primary color is red.",
        "The capital of France is Paris.",
    ]
    after = ["", ""]
    result = comparator.compare(prompts, before, after)

    assert result.before_mean > result.after_mean
    assert result.overall_delta < 0


def test_diagnoser_flags_empty_outputs():
    scorer = Scorer()
    prompts = ["Explain photosynthesis in one sentence."]
    outputs = [""]
    scores = [scorer.score(prompts[0], outputs[0])]
    diagnosis = Diagnoser().diagnose_outputs(scores, outputs, prompts)

    assert diagnosis.issues
    assert diagnosis.should_continue_training is False or diagnosis.overall_health < 1.0
    assert diagnosis.summary
