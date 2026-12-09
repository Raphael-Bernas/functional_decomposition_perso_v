"""Natural ARC questions with paired six-span edits and fixed answer choices."""

from itertools import product
import numpy as np
from dataset import DATASETS, fetch_datasets, load_examples


def spans(text):
    words = text.split()
    return [" ".join(x.tolist()) for x in np.array_split(words, 6)]


def materialize_qa(case):
    prompts = []
    for bits in product(range(2), repeat=6):
        question = " ".join(
            case["slots"][i] if bit else case["alternative"][i] for i, bit in enumerate(bits)
        )
        prompts.append(
            "Question: "
            + question
            + "\n"
            + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(case["choices"]))
            + "\nAnswer:"
        )
    return dict(prompts=prompts, gold=None, targets=None)


def qa_cases(data_dir, count=96):
    tasks = ("arc_easy", "arc_challenge")
    fetch_datasets(data_dir, tasks)
    cases = []
    for task in tasks:
        pool = load_examples(data_dir, 500, 451092, (task,))
        usable = [
            x
            for x in pool
            if 8 <= len(x.context.split()) <= 48 and all(len(c.split()) <= 22 for c in x.choices)
        ]
        half = len(usable) // 2
        accepted = 0
        for x, donor in zip(usable[:half], usable[half:]):
            target = spans(x.context)
            replacement = spans(donor.context)
            if any(a.casefold() == b.casefold() for a, b in zip(target, replacement)):
                continue
            pair = []
            for law, other in [("placeholder", ["[...]"] * 6), ("donor_text", replacement)]:
                case = dict(
                    case_id=f"{x.stable_id}-{law}",
                    panel="qa",
                    family=f"{task}_{law}",
                    block=accepted,
                    split="test",
                    cluster=x.stable_id,
                    shape=[2] * 6,
                    slots=target,
                    alternative=other,
                    choices=list(x.choices),
                    answer_words=[" A", " B", " C", " D"],
                    gold_index=x.correct,
                    intact_index=63,
                    gold_groups=[],
                    target_order=None,
                    upstream=DATASETS[task].url,
                    source_sha256=DATASETS[task].sha256,
                    source_id=x.id,
                    donor_id=donor.id,
                    swap=law,
                )
                if len(set(materialize_qa(case)["prompts"])) != 64:
                    break
                pair.append(case)
            if len(pair) == 2:
                cases.extend(pair)
                accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError(f"Only {accepted} eligible paired questions in {task}")
    return cases
