"""Batch loader against the packaged sample corpus."""

from self_healing_trainer.data import BatchLoader, TrainingExample, sample_data_dir


def test_sample_loader_reads_every_batch_and_builds_a_curriculum():
    loader = BatchLoader(str(sample_data_dir()))

    assert loader.num_batches == 7
    examples = loader.load_all()
    assert examples
    assert all(isinstance(example, TrainingExample) for example in examples)
    assert all(example.prompt and example.response for example in examples)

    coding = loader.load_by_domain("coding")
    assert coding
    assert {example.category for example in coding} == {"coding"}

    ordered = loader.get_curriculum_order("easy_to_hard")
    assert len(ordered) == len(examples)
    assert "BatchLoader" in loader.summary()


def test_messages_and_prompt_formats_normalize(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        "\n".join([
            '{"prompt": "Hi", "response": "Hello", "category": "chat", "difficulty": "easy"}',
            '{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}], "category": "math", "difficulty": "hard"}',
        ]) + "\n",
        encoding="utf-8",
    )
    loader = BatchLoader(str(tmp_path))
    examples = loader.load_batch("mixed.jsonl")

    assert examples[0].original_format == "prompt_response"
    assert examples[1].original_format == "messages"
    assert examples[1].prompt == "2+2?"
    assert examples[1].response == "4"
    assert examples[1].to_messages()[0]["role"] == "user"
