"""Pinned public datasets and a unified, zero-shot multiple-choice prompt."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import string
import tempfile
from typing import Iterable, Sequence
from urllib.request import Request, urlopen

import numpy as np


@dataclass(frozen=True)
class Dataset:
    filename: str
    split: str
    choice_count: int
    url: str
    sha256: str


DATASETS = {
    "arc_easy": Dataset(
        "arc_easy_test.parquet", "test", 4,
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/"
        "547c80c1b531504a731b16f3f74dc7a07656923b/ARC-Easy/ai2_arc-test.parquet",
        "28422bead34e68291d6bcf3ebf5a34fb7929093f521589ded6f8c8966088e632",
    ),
    "arc_challenge": Dataset(
        "arc_challenge_test.parquet", "test", 4,
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/"
        "547c80c1b531504a731b16f3f74dc7a07656923b/ARC-Challenge/ai2_arc-test.parquet",
        "b8e71916ead552c4e3bb05e3506bfbe4b5caa93b155e680fabb74dcb1ba14ec0",
    ),
    "hellaswag": Dataset(
        "hellaswag_validation.parquet", "validation", 4,
        "https://huggingface.co/datasets/Rowan/hellaswag/resolve/"
        "218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    ),
    "commonsense_qa": Dataset(
        "commonsense_qa_validation.jsonl", "validation", 5,
        "https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl",
        "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a",
    ),
}


@dataclass(frozen=True)
class Example:
    task: str
    split: str
    id: str
    context: str
    choices: tuple[str, ...]
    correct: int

    @property
    def stable_id(self) -> str:
        key = f"{self.task}\0{self.split}\0{self.id}".encode("utf-8")
        return f"{self.task}-{hashlib.sha256(key).hexdigest()[:16]}"


@dataclass(frozen=True)
class FormattedExample:
    text: str
    mutable_span: tuple[int, int]
    labels: tuple[str, ...]
    correct_label: str
    stable_id: str


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_manifest(data_dir: Path, tasks: Sequence[str] = tuple(DATASETS)) -> dict:
    """Content addresses for recording which exact files a run used."""
    manifest = {}
    for task in tasks:
        spec = DATASETS[task]
        path = Path(data_dir) / spec.filename
        sha256 = _digest(path)
        manifest[task] = {
            "filename": spec.filename,
            "split": spec.split,
            "choice_count": spec.choice_count,
            "upstream_url": spec.url,
            "sha256": sha256,
            "matches_pinned_source": sha256 == spec.sha256,
        }
    return manifest


def fetch_datasets(data_dir: Path, tasks: Sequence[str] = tuple(DATASETS)) -> None:
    """Download immutable input files, checking content before publishing them."""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        spec = DATASETS[task]
        destination = directory / spec.filename
        if destination.is_file() and _digest(destination) == spec.sha256:
            continue
        request = Request(spec.url, headers={"User-Agent": "token-decomposition-study/1"})
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if _digest(temporary) != spec.sha256:
                raise ValueError(f"{task} contents do not match the pinned SHA-256")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _documents(path: Path) -> Iterable[dict]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches():
            yield from batch.to_pylist()


def _clean(text: str) -> str:
    return " ".join(text.split())


def _hellaswag_text(text: str) -> str:
    return _clean(re.sub(r"\[[^]]*\]", "", text.replace(" [title]", ". ")))


def _parse(task: str, docs: Iterable[dict]) -> list[Example]:
    examples = []
    seen = set()
    spec = DATASETS[task]
    split = spec.split
    for row_index, doc in enumerate(docs):
        if task == "hellaswag":
            identifier = f"{doc['ind']}@{row_index}"
            context = _hellaswag_text(f"{doc['activity_label']}: {doc['ctx_a']} {doc['ctx_b'].capitalize()}")
            choices = tuple(_hellaswag_text(text) for text in doc["endings"])
            correct = int(doc["label"])
        else:
            identifier = str(doc["id"])
            question = doc["question"]
            if isinstance(question, dict):
                context = _clean(question["stem"])
                records = question["choices"]
            else:
                context = _clean(question)
                records = doc["choices"]
            if isinstance(records, dict):
                labels, texts = records["label"], records["text"]
            else:
                labels, texts = zip(*[(record["label"], record["text"]) for record in records])
            choices = tuple(_clean(text) for text in texts)
            correct = list(labels).index(doc["answerKey"])
        # Exclude the handful of ARC prompts with three or five choices
        # before balancing answer letters in the fixed-arity study.
        if len(choices) != spec.choice_count:
            continue
        if identifier in seen:
            raise ValueError(f"Duplicate ID for {task}/{split}: {identifier}")
        if not context or not all(choices) or not 0 <= correct < len(choices):
            raise ValueError(f"Invalid labeled example for {task}/{split}: {identifier}")
        seen.add(identifier)
        examples.append(Example(task, split, identifier, context, choices, correct))
    return examples


def _round_robin(items: Iterable[Iterable]) -> Iterable:
    queues = deque(iter(item) for item in items)
    while queues:
        queue = queues.popleft()
        try:
            yield next(queue)
        except StopIteration:
            continue
        queues.append(queue)


def load_examples(data_dir: Path, per_task: int, seed: int,
                  tasks: Sequence[str] = tuple(DATASETS)) -> list[Example]:
    """Interleave tasks with a deterministic, label-balanced order within each.

    The seed changes the sample without looking at model outputs or donor
    eligibility. For a fixed seed, smaller per_task values give nested samples.
    """
    if per_task < 1:
        raise ValueError("per_task must be positive")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Specify a nonempty list of distinct tasks")
    selections = []
    for task in tasks:
        spec = DATASETS[task]
        path = Path(data_dir) / spec.filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Fetch the pinned input files with the dataset CLI.")
        strata = defaultdict(list)
        for example in _parse(task, _documents(path)):
            strata[example.correct].append(example)
        task_seed = int.from_bytes(hashlib.sha256(f"{seed}:{task}".encode()).digest()[:8], "little")
        random = np.random.default_rng(task_seed)
        buckets = [strata[int(label)] for label in random.permutation(sorted(strata))]
        for bucket in buckets:
            random.shuffle(bucket)
        chosen = list(islice(_round_robin(buckets), per_task))
        if len(chosen) != per_task:
            raise ValueError(f"{task} has {len(chosen)} examples for a requested sample of {per_task}")
        selections.append(chosen)
    return list(_round_robin(selections))


def format_example(example: Example) -> FormattedExample:
    instruction = (
        "Choose the best continuation. Respond with its option letter."
        if example.task == "hellaswag"
        else "Choose the best answer. Respond with its option letter."
    )
    prefix = instruction + "\n\n"
    labels = tuple(string.ascii_uppercase[:len(example.choices)])
    choices = "\n".join(f"{label}. {text}" for label, text in zip(labels, example.choices))
    text = f"{prefix}{example.context}\n\n{choices}\n\nAnswer:"
    return FormattedExample(text, (len(prefix), len(prefix) + len(example.context)),
                            labels, labels[example.correct], example.stable_id)


def choice_token_ids(tokenizer, prepared: FormattedExample) -> tuple[int, ...]:
    """Resolve the actual one-token label suffixes of the exact native prompt."""
    prefix = tokenizer.encode(prepared.text, add_special_tokens=False)
    for space in (" ", ""):
        ids = []
        for label in prepared.labels:
            filled = tokenizer.encode(prepared.text + space + label, add_special_tokens=False)
            if len(filled) != len(prefix) + 1 or filled[:-1] != prefix:
                break
            ids.append(int(filled[-1]))
        if len(ids) == len(prepared.labels) and len(set(ids)) == len(ids):
            return tuple(ids)
    raise ValueError("The tokenizer could not represent the answer labels as distinct one-token suffixes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "manifest"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tasks", choices=DATASETS, nargs="+", default=tuple(DATASETS))
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_datasets(args.data_dir, args.tasks)
    print(json.dumps(source_manifest(args.data_dir, args.tasks), indent=2))


if __name__ == "__main__":
    main()
