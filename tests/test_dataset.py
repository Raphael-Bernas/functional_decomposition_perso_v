import json

from dataset import (
    DATASETS, _parse, choice_token_ids, format_example, load_examples,
)


def test_hellaswag_ids_remain_distinct_when_source_indices_repeat():
    doc = dict(ind=180, activity_label="Cooking", ctx_a="She opens the oven.",
               ctx_b="she", endings=["closes it", "smiles", "leaves", "laughs"], label="0")
    examples = _parse("hellaswag", [doc, {**doc, "ctx_a": "She opens the door."}])
    assert len({example.stable_id for example in examples}) == 2
    assert examples[0].context == "Cooking: She opens the oven. She"


def test_commonsense_prompt_and_nested_sample(tmp_path):
    task = "commonsense_qa"
    choices = [{"label": label, "text": label.lower()} for label in "ABCDE"]
    docs = [
        {"id": str(i), "answerKey": "ABCDE"[i % 5],
         "question": {"stem": f"Which is choice {i}?", "choices": choices}}
        for i in range(10)
    ]
    path = tmp_path / DATASETS[task].filename
    path.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    small = load_examples(tmp_path, 5, 412, [task])
    large = load_examples(tmp_path, 10, 412, [task])
    assert small == large[:5]
    assert {example.correct for example in small} == set(range(5))
    for example in small:
        formatted = format_example(example)
        assert formatted.text[slice(*formatted.mutable_span)] == example.context
        assert formatted.correct_label == "ABCDE"[example.correct]
        assert formatted.text.endswith("Answer:")

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            prefix = formatted.text
            if text == prefix:
                return [42]
            return [42, ord(text.removeprefix(prefix).strip())]

    assert choice_token_ids(Tokenizer(), formatted) == tuple(map(ord, "ABCDE"))
