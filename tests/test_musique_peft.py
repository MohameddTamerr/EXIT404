from __future__ import annotations

import json


def test_lora_config_is_official_seq2seq_configuration() -> None:
    from evaluation.musique_peft import lora_config
    from peft import TaskType

    config = lora_config()
    assert config.task_type == TaskType.SEQ_2_SEQ_LM
    assert config.r == 4
    assert config.lora_alpha == 8
    assert config.lora_dropout == 0.05
    assert config.target_modules == {"q", "v"}


def test_training_examples_use_hop_answers_and_supporting_evidence() -> None:
    from evaluation.musique_peft import training_examples

    row = {
        "id": "train-one",
        "question": "Where was #1 founded?",
        "answer": "Paris",
        "question_decomposition": [
            {"question": "What city is the museum in?", "answer": "Lyon", "paragraph_support_idx": 0},
            {"question": "Where was #1 founded?", "answer": "Paris", "paragraph_support_idx": 1},
        ],
        "paragraphs": [
            {"idx": 0, "title": "Museum", "paragraph_text": "The museum is in Lyon.", "is_supporting": True},
            {"idx": 1, "title": "History", "paragraph_text": "Lyon was founded near Paris.", "is_supporting": True},
            {"idx": 2, "title": "Distractor", "paragraph_text": "Ignore unrelated evidence.", "is_supporting": False},
        ],
    }
    examples = training_examples([row])
    assert len(examples) == 3
    assert examples[0]["answer"] == "Lyon"
    assert examples[1]["question"] == "Where was Lyon founded?"
    assert examples[1]["answer"] == "Paris"
    assert examples[2]["stage"] == "final"
    assert all("Distractor" not in example["context"] for example in examples)


def test_bm25_context_uses_text_query_not_support_labels() -> None:
    from evaluation.musique_peft import bm25_context

    row = {
        "question": "Which planet is known as the red planet?",
        "paragraphs": [
            {"idx": 0, "title": "A", "paragraph_text": "Mars is called the red planet.", "is_supporting": False},
            {"idx": 1, "title": "B", "paragraph_text": "The library opened in 1940.", "is_supporting": True},
        ],
    }
    context, ids = bm25_context(row, top_k=1, return_indices=True)
    assert "Mars" in context
    assert "library" not in context
    assert ids == [0]


def test_answer_metrics_return_precision_recall_f1_and_exact_match() -> None:
    from evaluation.musique_peft import score

    assert score("Mars.", "mars") == {"em": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    partial = score("red planet", "red")
    assert partial == {"em": 0.0, "precision": 0.5, "recall": 1.0, "f1": 2 / 3}
    assert score("red", "blue")["f1"] == 0.0


def test_adapter_save_reload_preserves_deterministic_inference(tmp_path) -> None:
    import torch
    from peft import PeftModel, TaskType, get_peft_model, LoraConfig
    from transformers import T5Config, T5ForConditionalGeneration

    config = T5Config(
        vocab_size=64,
        d_model=32,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    torch.manual_seed(42)
    model = get_peft_model(T5ForConditionalGeneration(config), LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        target_modules=["q", "v"],
    )).eval()
    input_ids = torch.tensor([[4, 5, 6, 1]])
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        before = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=8)
    model.save_pretrained(tmp_path, safe_serialization=True)
    model.get_base_model().config.save_pretrained(tmp_path)
    torch.manual_seed(42)
    base = T5ForConditionalGeneration(config)
    reloaded = PeftModel.from_pretrained(base, tmp_path).eval()
    with torch.inference_mode():
        after = reloaded.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=8)
    assert (tmp_path / "adapter_config.json").is_file()
    assert (tmp_path / "adapter_model.safetensors").is_file()
    assert torch.equal(before, after)
    assert json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))["peft_type"] == "LORA"
