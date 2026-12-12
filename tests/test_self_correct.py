"""Self-critique and the confidence gate."""

from self_healing_trainer.self_correct import (
    ConfidenceGate,
    GateAction,
    RevisionLoop,
    SelfCritiquer,
)


def test_rule_critique_asks_for_a_revision_of_an_empty_answer():
    result = SelfCritiquer().critique("Explain gravity.", "")
    assert result.needs_revision is True
    assert result.overall_score < 0.8
    assert result.critiques


def test_revision_loop_uses_the_generator():
    def generate(prompt):
        if "issues" in prompt.lower() or "revise" in prompt.lower():
            return "Gravity is the attraction between masses. It keeps planets in orbit."
        return ""

    outcome = RevisionLoop(generate_fn=generate, max_iterations=2, target_score=0.5).run(
        "Explain gravity in one sentence."
    )
    assert outcome["final_response"]
    assert outcome["iterations"] >= 1


def test_confidence_gate_passes_a_specific_answer_and_blocks_a_blank_one():
    gate = ConfidenceGate()
    passed = gate.check("What is 2 + 2?", "2 + 2 equals 4.")
    uncertain = gate.check(
        "What is 2 + 2?",
        "I think maybe possibly it might be perhaps I'm not sure probably I believe",
    )

    assert passed.action == GateAction.PASS
    assert passed.confidence > uncertain.confidence
    assert uncertain.action in {GateAction.BLOCK, GateAction.CAVEAT, GateAction.ESCALATE, GateAction.RETRY}
    assert gate.stats["total"] == 2
